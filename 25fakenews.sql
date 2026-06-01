-- phpMyAdmin SQL Dump
-- version 2.11.6
-- http://www.phpmyadmin.net
--
-- Host: localhost
-- Generation Time: Jan 21, 2025 at 04:40 AM
-- Server version: 5.0.51
-- PHP Version: 5.2.6

SET SQL_MODE="NO_AUTO_VALUE_ON_ZERO";


/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!40101 SET @OLD_CHARACTER_SET_RESULTS=@@CHARACTER_SET_RESULTS */;
/*!40101 SET @OLD_COLLATION_CONNECTION=@@COLLATION_CONNECTION */;
/*!40101 SET NAMES utf8 */;

-- App.py connects to this database name:
CREATE DATABASE IF NOT EXISTS `25fakenews` DEFAULT CHARACTER SET utf8 COLLATE utf8_general_ci;
USE `25fakenews`;

--
-- Database: `25fakenews` (tables below; dump header previously referenced 1blogdb)
--

-- --------------------------------------------------------

--
-- Table structure for table `blogtb`
--

CREATE TABLE `blogtb` (
  `bid` bigint(250) NOT NULL auto_increment,
  `UserName` varchar(250) NOT NULL,
  `Heading` varchar(250) NOT NULL,
  `Image` varchar(250) NOT NULL,
  `Info` varchar(250) NOT NULL,
  `Type` varchar(250) NOT NULL,
  `Profile` varchar(250) NOT NULL,
  PRIMARY KEY  (`bid`)
) ENGINE=InnoDB DEFAULT CHARSET=latin1 AUTO_INCREMENT=1 ;

--
-- Dumping data for table `blogtb`
--


-- --------------------------------------------------------

--
-- Table structure for table `commenttb`
--

CREATE TABLE `commenttb` (
  `cid` bigint(250) NOT NULL auto_increment,
  `UserName` varchar(250) NOT NULL,
  `Comment` varchar(250) NOT NULL,
  `Heading` varchar(250) NOT NULL,
  `Profile` varchar(250) NOT NULL,
  `OUserName` varchar(250) NOT NULL,
  PRIMARY KEY  (`cid`)
) ENGINE=InnoDB DEFAULT CHARSET=latin1 AUTO_INCREMENT=1 ;

--
-- Dumping data for table `commenttb`
--


-- --------------------------------------------------------

--
-- Table structure for table `liketb`
--

CREATE TABLE `liketb` (
  `lid` bigint(250) NOT NULL auto_increment,
  `UserName` varchar(250) NOT NULL,
  `Likes` varchar(250) NOT NULL,
  `Heading` varchar(250) NOT NULL,
  PRIMARY KEY  (`lid`)
) ENGINE=InnoDB DEFAULT CHARSET=latin1 AUTO_INCREMENT=1 ;

--
-- Dumping data for table `liketb`
--


-- --------------------------------------------------------

--
-- Table structure for table `regtb`
--

CREATE TABLE `regtb` (
  `uid` bigint(250) NOT NULL auto_increment,
  `Name` varchar(250) NOT NULL,
  `Age` varchar(250) NOT NULL,
  `Gender` varchar(250) NOT NULL,
  `Mobile` varchar(250) NOT NULL,
  `Email` varchar(250) NOT NULL,
  `Address` varchar(250) NOT NULL,
  `Profile` varchar(250) NOT NULL,
  `UserName` varchar(250) NOT NULL,
  `Password` varchar(250) NOT NULL,
  PRIMARY KEY  (`uid`)
) ENGINE=InnoDB DEFAULT CHARSET=latin1 AUTO_INCREMENT=1 ;

--
-- Dumping data for table `regtb`
--

